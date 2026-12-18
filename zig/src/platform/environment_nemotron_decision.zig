//! Nemotron Decision's opt-in switches on CUDA, each off by default: the exact BF16 reads never read them.
const Rule = @import("environment.zig").Rule;

pub const rules = [_]Rule{
    .{ .name = "TF_NEMOTRON_DECISION_FP8_ATTENTION", .scope = .cuda, .kind = .flag, .blank_default = false, .forms = "0 or 1 (default 0; 1 runs Nemotron Decision's attention in FP8 with FP32 softmax on Spark-class GPUs: faster, approximate, outside the exact receipts)" },
    .{ .name = "TF_NEMOTRON_DECISION_BATCH", .scope = .cuda, .kind = .flag, .blank_default = false, .forms = "0 or 1 (default 0; 1 lets one Nemotron Decision pass take every waiting request's reads that fit: more decisions a second under load, a read's bits may then differ from its solo run)" },
};

pub fn cases(comptime Case: type) @TypeOf(Cases(Case).all) {
    return Cases(Case).all;
}

fn Cases(comptime Case: type) type {
    return struct {
        const all = [_]Case{
            .{ .name = "TF_NEMOTRON_DECISION_FP8_ATTENTION", .raw = "0", .n = 0 },
            .{ .name = "TF_NEMOTRON_DECISION_FP8_ATTENTION", .raw = "1", .n = 1 },
            .{ .name = "TF_NEMOTRON_DECISION_BATCH", .raw = "0", .n = 0 },
            .{ .name = "TF_NEMOTRON_DECISION_BATCH", .raw = "1", .n = 1 },
        };
    };
}
