# Published DeepSeek-V4.1 metadata facts

Only JSON metadata was supplied; no shard tensor payload was read.
Configs are compact serializations of the full supplied JSON objects. Tensor fixtures select unmodified dtype/shape/data_offsets facts.
`shard` identifies the original safetensors filename. Offsets remain relative to the shard's data section.
`source-files.sha256` hashes the full supplied config/index/header JSON files used by these selected fixtures, excluding AppleDouble files.
The complete 93-file JSON audit and all source-file SHA-256 values are retained separately in the task data report.
These are supplied JSON-file hashes, not safetensors payload hashes; no tensor payload was supplied.

- bertholomus/DeepSeek-V4.1-Flash-1017-EXL3-2.5bpw@fdae35e8f1236f0a140e65566894875a6072a73c: 41 header files; 192496 tensor names.
- deepseek-ai/DeepSeek-V4.1-Flash-1017@08c8657f02291e11b6f6b63e0e16014f8e748518: 48 header files; 96085 tensor names.

No Zig reader, loader, test or GPU ran. Header arithmetic does not establish payload marker values or F32-to-BF16 exactness.
