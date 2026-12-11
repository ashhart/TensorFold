//! Single-chunk prompt variants replace the original scaled-code prompt tiles, including non-finite values.
const core = @import("core");
const c = core.contract.spec;
fn depth(s: c.Shape) usize {
    return s.k / 16 + 16;
}
const up = [_]c.Shape{ .{ .rows = 1, .n = 1024, .k = 4096 }, .{ .rows = 32, .n = 1024, .k = 4096 }, .{ .rows = 33, .n = 640, .k = 2560 }, .{ .rows = 130, .n = 640, .k = 2560 } };
const down = [_]c.Shape{ .{ .rows = 1, .n = 4096, .k = 1024 }, .{ .rows = 32, .n = 4096, .k = 1024 }, .{ .rows = 33, .n = 2560, .k = 640 }, .{ .rows = 130, .n = 2560, .k = 640 } };
pub fn spec(kind: anytype) c.Spec {
    const is_down = kind == .prompt_down;
    const relu = kind == .prompt_relu;
    return .{ .name = "cuda NVFP4 prompt opt-in", .accum = .f32, .depth = depth, .ops = 1, .mids = if (is_down) 0 else if (relu) 1 else 3, .out = .bf16, .replaces = if (is_down) "tf_nvfp4_prompt_down" else if (relu) "tf_nvfp4_prompt_relu2" else "tf_nvfp4_prompt_swiglu", .nan = .{ .stated = "same output bytes as software prompt tiles for non-finite inputs and global/block scales" }, .tiles = .{ .{ .size = 32 }, .{ .size = if (is_down or relu) 256 else 128, .step = 32, .min = 32 }, .{ .size = 64, .step = 32, .min = 32 } }, .served = if (is_down) &down else &up, .sums = .{ .bf16 = 30, .why = "the output and epilogue round to bf16; the scaled-code prompt chain remains FP32" } };
}
