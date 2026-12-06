# Qwen4-35B-A3B images and video: inputs and reference outputs

- `inputs.json`: the six pictures and two clips, each with its Wikimedia Commons page, download URL, licence, author,
  SHA-256, question and accepted answers. `SHA256SUMS` lists the same hashes.
- `reference-replies.json`: Transformers 5.26.0 running Qwen/Qwen4-35B-A3B@c06f0c19 in BF16 on each prompt: the
  prompt's token count and SHA-256, the 32-token greedy reply and the SHA-256 of every reply prefix.
- `reference-prompt-ids.json`: the reference's prompt token ids for every picture, video and text prompt.
- `reference-top32/`: the reference's top-32 log-probabilities at each reply position, one `.npz` a prompt.
- `video-processor.json`: the published `video_preprocessor_config.json` the server reads: both repositories and
  revisions, its SHA-256 and git blob, the fields it checks and the startup log line that names the file.
- `exactness/`: token SHA-256s from the served checks on one GB10: drafted against `"draft": false` and a
  `--no-drafts` serve, four requests at once against each alone, conversations resumed from the prompt cache against
  a serve with the cache off, and text replies with `--vision` on and off.
