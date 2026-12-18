//! Clef-2's opt-in fast tier on Spark: approximate arithmetic outside the exact receipts, every switch off by default.
const Rule = @import("environment.zig").Rule;

pub const rules = [_]Rule{
    .{ .name = "TF_CLEF_FAST_EXPERTS", .scope = .cuda, .kind = .u64, .only = &.{ 0, 1, 4 }, .forms = "0, 1 or 4 (default 0; 1 runs Clef-2's routed experts in MXFP8 on Spark, 4 with MXFP4 weights and MXFP8 activations: faster, approximate, outside the exact receipts)" },
    .{ .name = "TF_CLEF_FAST_ATTENTION", .scope = .cuda, .kind = .flag, .blank_default = false, .forms = "0 or 1 (default 0; 1 runs Clef-2's full-attention layers as one fused flash kernel on Spark: faster, rounds differently from the exact receipts)" },
    .{ .name = "TF_CLEF_FAST_DELTA", .scope = .cuda, .kind = .flag, .blank_default = false, .forms = "0 or 1 (default 0; 1 runs Clef-2's gated delta-net recurrence as one kernel a layer on Spark: faster, rounds differently from the exact receipts)" },
    .{ .name = "TF_CLEF_FAST_MIX", .scope = .cuda, .kind = .flag, .blank_default = false, .forms = "0 or 1 (default 0; 1 runs Clef-2's hyper-connection mixes as two fused passes over the streams on Spark, with the projections on tensor cores: faster, rounds differently from the exact receipts)" },
    .{ .name = "TF_CLEF_FAST_DENSE", .scope = .cuda, .kind = .flag, .blank_default = false, .forms = "0 or 1 (default 0; 1 uses MXFP8 for Clef-2's large dense projections on Spark: approximate, outside the exact receipts)" },
    .{ .name = "TF_CLEF_FAST_TOKEN_SPLIT", .scope = .cuda, .kind = .flag, .blank_default = false, .forms = "0 or 1 (default 0: with the fast experts, --tp 2|4 splits each decision byte-identical to one rank's by gathering the routed rows; 1 splits the per-token work by tokens instead: faster, approximate, expert partial sums add per rank and reduce in BF16)" },
};

pub fn cases(comptime Case: type) []const Case {
    return &.{
        .{ .name = "TF_CLEF_FAST_EXPERTS", .raw = "0", .n = 0 },
        .{ .name = "TF_CLEF_FAST_EXPERTS", .raw = "1", .n = 1 },
        .{ .name = "TF_CLEF_FAST_EXPERTS", .raw = "4", .n = 4 },
        .{ .name = "TF_CLEF_FAST_ATTENTION", .raw = "0", .n = 0 },
        .{ .name = "TF_CLEF_FAST_ATTENTION", .raw = "1", .n = 1 },
        .{ .name = "TF_CLEF_FAST_DELTA", .raw = "0", .n = 0 },
        .{ .name = "TF_CLEF_FAST_DELTA", .raw = "1", .n = 1 },
        .{ .name = "TF_CLEF_FAST_MIX", .raw = "0", .n = 0 },
        .{ .name = "TF_CLEF_FAST_MIX", .raw = "1", .n = 1 },
        .{ .name = "TF_CLEF_FAST_DENSE", .raw = "0", .n = 0 },
        .{ .name = "TF_CLEF_FAST_DENSE", .raw = "1", .n = 1 },
        .{ .name = "TF_CLEF_FAST_TOKEN_SPLIT", .raw = "0", .n = 0 },
        .{ .name = "TF_CLEF_FAST_TOKEN_SPLIT", .raw = "1", .n = 1 },
    };
}
