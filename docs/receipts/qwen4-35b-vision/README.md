# Qwen4-35B-A3B images and video: inputs and reference outputs

- `inputs.json`: the six pictures and two clips, each with its Wikimedia Commons page, download URL, licence, author,
  SHA-256, question and accepted answers. `SHA256SUMS` lists the same hashes.
- `reference-replies.json`: Transformers 5.26.0 running Qwen/Qwen4-35B-A3B@c06f0c19 in BF16 on each prompt: the
  prompt's token count and SHA-256, the 32-token greedy reply and the SHA-256 of every reply prefix.
- `reference-prompt-ids.json`: the reference's prompt token ids for every picture, video and text prompt.
- `reference-top32/`: the reference's top-32 log-probabilities at each reply position, one `.npz` a prompt.
