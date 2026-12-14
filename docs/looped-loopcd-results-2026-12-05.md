# LoopCD recorded results

Recorded by @ronald337k on CUDA sm_121 (GB10), 5–6 December 2026.
These receipts predate this restack. They do not qualify the restacked binaries.
LoopCD stays opt-in; the published sidecar sets omega to zero.
Receipt packet: `a5a901975b`. Recorded binaries: baseline `c56850092c`, candidate `2653c31f41`.
Model: nvidia/Qwen3.8-Flash-Next-FP4-Local@b9ce18a6887e18c089fdea8509a33e63429a3300.
Overlay: alesha-pro/Looped-Qwen3.8-Flash-Next@6dd1db3e9e66ae80e29cfc816f604cc0960e0cec.

## Recorded identity checks

| Check | Result |
|---|---|
| (info) LoopCD build T=2, no flag, equals the committed T=2 refs | PASS, 0 differ |
| (info) base T=2 equals the committed T=2 refs | PASS, 0 differ |
| LoopCD build T=2, no flag, equals base T=2 | PASS, 0 differ |
| LoopCD build T=3, no flag, equals base T=3 | PASS, 0 differ |
| LoopCD build T=3, `--loop-cd-omega 0`, equals base T=3 | PASS, 0 differ |
| T=3, `--loop-cd-omega 0`, `--no-drafts`, equals base T=3 `--no-drafts` | PASS, 0 differ |
| T=3, ω 0.15: drafts equal `--no-drafts` | PASS, 0 differ |
| Control: T=3, ω 0.15 differs from ω 0 | PASS, 9 of 11 cells differ (first divergence at token 3 to 195) |
| T=2, ω 0.15: `ref first` equals `ref prev` | PASS, 0 differ |
| T=3, ω 0.15, `ref first`: drafts equal `--no-drafts` | PASS, 0 differ |
| Control: T=3, ω 0.15, `ref first` differs from `ref prev` | PASS, 9 of 11 cells differ |
| T=1, LoopCD build with `--loop-cd-omega 0.15 --loop-cd-ref first`, equals baseline T=1 | PASS, 11 cells, 2,816 tokens, 0 differ |

## Token SHA-256 per sweep configuration

Each full digest below hashes UTF-8 JSON of the recorded token-ID arrays in prompt order,
using compact separators. The last column preserves the original receipt's 16-digit digest prefix.
All 14 configurations contain 39 prompts. This is a data reduction, not a new device run.

| Passes | Omega | Reference | SHA-256 of token arrays | Recorded prefix |
|---|---|---|---|---|
| 3 | 0 | prev | `b546059c1f85fe3028a726d7a075eebf55d83ff715cea368bffef594c085fa59` | `5d773524e18e64b8` |
| 3 | 0.1 | prev | `02833011dc948019f5ceb8e7fad1baf60b52652027ce9e3b46da20096e266330` | `a0b847df44861a8c` |
| 3 | 0.15 | prev | `2a417cd873558e6144d66fa0593e4d3986c3a76842404b710c8ef9c260afe61a` | `45eb18f483e50e19` |
| 3 | 0.25 | prev | `22a924b0cefbd6f880abb635778e1df52208ffd65157959e68ee9968c55959f0` | `a77a7c88e8217592` |
| 3 | 0.1 | first | `9c2a27494a14ba2e30492a8a08dc0c5f1c972d92be9d2a1f7ca5f20f39649302` | `e4339b9d62cc10ef` |
| 3 | 0.15 | first | `b512812f8f7708f8545e44ac9690621b2884627dda36f4ad9a57926879bcb226` | `00dfd58f906806cf` |
| 3 | 0.25 | first | `8a7e812ee228392d92a5327846e584d696e9e9a19bd460c564c2474415165e9d` | `745e5483663c82ff` |
| 4 | 0 | prev | `63649c8c6c5968b7dace62ec53af84d008596966d9d982156a747c0a107b48cd` | `ee1eabb88ff123fd` |
| 4 | 0.1 | prev | `db404124d45ab475f16824dd1d4c35b90dea7480a12c6f8e113cb0e5f7c1385f` | `2f103df71ff02dae` |
| 4 | 0.15 | prev | `292a18ecc6f1cae7f6292833dbb989ad11eb1e4400cf53dfe39afd9ca125b608` | `d05f5f1621b05fb1` |
| 4 | 0.25 | prev | `9fecec42596d8afbeb222d8bd0ae6ce6447b344ab6ebe72978a24dbe79808a1b` | `a207b39366c89ce3` |
| 4 | 0.1 | first | `6e91c117d42c228c43a3ae86a7dc0fd11fc7d2b3b56d5def2cd952b18fe3baa3` | `9049a08753984f4c` |
| 4 | 0.15 | first | `fa7738ebe17aaef787ed7647c56ef231d69be14ba61359c340e73798f1db0362` | `7ed5044106d69d87` |
| 4 | 0.25 | first | `42889914b9b60c18da8ea8f9e8d6f5d0b47dfbc99c50cf4dcd9641d3fb0d0266` | `347bf473d588c7a2` |

## Recorded kernel contract

```text
(filtered) SUMMARY 3 kernels: 3 pass gates 1-4, 0 fail, 0 known findings; 3 controls: 3 red as planted, 0 missed; 0 limit problems; gates 207 ms, limits 0 ms
```

No restacked CUDA compile or GPU run is asserted here. Concurrency, resumed versus fresh prompts,
warm caches, and a build without the adapter against main still need device checks.
The large raw output directory is omitted. Token hashes preserve the recorded sequences' identity.
