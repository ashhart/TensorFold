//! Frozen native-unit digests derived from FORMAT.md; FP4 code8 retains negative zero.
pub const cases = .{
    .{ 128, false, "mxfp4", "4c8887ece0b8e38d679b058c17107d968efd10860290a87748327375c4518426" },
    .{ 128, false, "fp8b32", "b197b6ff4f16aa4ea0036b713de0aac63bc1743c0c73d87ab333b82cbde462ad" },
    .{ 128, true, "mxfp4", "4c8887ece0b8e38d679b058c17107d968efd10860290a87748327375c4518426" },
    .{ 128, true, "fp8b32", "b197b6ff4f16aa4ea0036b713de0aac63bc1743c0c73d87ab333b82cbde462ad" },
    .{ 2048, false, "mxfp4", "1b2339206203ba902366dfd77d4ae767b6daf4e36ff7d3efcd0e95f6fbd74f5b" },
    .{ 2048, false, "fp8b32", "665ca2e87613f6524e7c55d2d2a2480b1127b5fc2f9c48b8abe393bf9a628fc7" },
    .{ 2048, true, "mxfp4", "1b2339206203ba902366dfd77d4ae767b6daf4e36ff7d3efcd0e95f6fbd74f5b" },
    .{ 2048, true, "fp8b32", "26d3e209078a3c5e4e8cc9e4dbac5486743af5dc6b9e15e851d56afa64e04387" },
};
