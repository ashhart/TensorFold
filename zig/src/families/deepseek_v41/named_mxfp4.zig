//! Zero-lossy refusal contract for TF_DSV41_DENSE_MXFP4 and TF_DSV41_HEAD_FP8 (runtime weight requantization disabled).
const env = @import("sys").environment;

pub const HeadMode = enum(u8) { bf16 = 0, fp8 = 1, mxfp4 = 2 };
pub const DenseMode = enum(u8) { off = 0, shared = 1, attn = 2, all = 3, ultra = 4 };

pub fn parseHeadMode(raw: ?[]const u8) !HeadMode {
    const mode: HeadMode = @fromBackingInt(@intCast(try env.value(u8, "TF_DSV41_HEAD_FP8", raw, 0)));
    if (mode != .bf16) return error.InvalidEnvironment;
    return .bf16;
}

pub fn headMode() !HeadMode {
    const mode: HeadMode = @fromBackingInt(@intCast(try env.read(u8, "TF_DSV41_HEAD_FP8", 0)));
    if (mode != .bf16) return error.InvalidEnvironment;
    return .bf16;
}

pub fn parseDenseMode(raw: ?[]const u8) !DenseMode {
    const mode: DenseMode = @fromBackingInt(@intCast(try env.value(u8, "TF_DSV41_DENSE_MXFP4", raw, 0)));
    if (mode != .off) return error.InvalidEnvironment;
    return .off;
}

pub fn denseMode() !DenseMode {
    const mode: DenseMode = @fromBackingInt(@intCast(try env.read(u8, "TF_DSV41_DENSE_MXFP4", 0)));
    if (mode != .off) return error.InvalidEnvironment;
    return .off;
}
