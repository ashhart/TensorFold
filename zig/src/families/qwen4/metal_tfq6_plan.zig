//! Whether Qwen4's TFP6 expert-block plan runs, and the scratch it and its check need; estimate and load share it.
const std = @import("std");
const top = @import("moe_geometry.zig").top;

/// TF_QWEN4_EXPERT_BLOCKS when unset or blank: off until exact device comparisons with main pass.
pub const blocks_default = false;

/// Rows the block plan serves; wider passes keep the batched kernels.
pub const block_rows = 32;

/// Runs only with the switch on and no tensor units: NAX serves M5, and its fallback keeps the batched kernels.
pub fn runs(on: bool, tensor_units: bool) bool {
    return on and !tensor_units;
}

/// Bytes of the block plan's work buffers for `rows` rows: quantized rows (as FP32), their scales, block dots.
pub fn blockBytes(rows: usize, hidden: usize, inter: usize) [3]usize {
    const units = rows * (top + 1);
    return .{
        units * @max(2 * hidden, inter) * 4,
        units * @max(2 * (hidden / 128), inter / 128) * 4,
        units * @max(2 * inter * (hidden / 128), hidden * (inter / 128)) * 4,
    };
}

/// The block plan's work buffers at the family's geometry when it runs, else zero.
pub fn scratch(hidden: usize, inter: usize, rows: usize, active: bool) usize {
    if (!active) return 0;
    const sizes = blockBytes(@min(rows, block_rows), hidden, inter);
    return sizes[0] + sizes[1] + sizes[2];
}

/// TF_QWEN4_EXPERT_BLOCKS_CHECK's snapshot and counts: allocated on every chip when it and the switch are on.
pub fn checkScratch(on: bool, check: bool) usize {
    return if (on and check) @import("metal_tfq6_check.zig").scratch_bytes else 0;
}

/// Everything the switch adds to the expert estimate and the load budget; zero with the switch off.
pub fn switchScratch(hidden: usize, inter: usize, rows: usize, on: bool, check: bool, tensor_units: bool) usize {
    return scratch(hidden, inter, rows, runs(on, tensor_units)) + checkScratch(on, check);
}

const t = std.testing;
const cfg = @import("config.zig");
const admission = @import("native_admission.zig");

test "Qwen4 TFP6 block plan: off by default, so every chip keeps main's kernels and budget" {
    try t.expect(!blocks_default);
    for ([_]bool{ false, true }) |tensor_units| try t.expect(!runs(blocks_default, tensor_units));
    try t.expectEqual(@as(usize, 0), scratch(2048, 512, 16, runs(blocks_default, false)));
}

test "Qwen4 TFP6 block plan: only the switch on before M5 runs it" {
    try t.expect(runs(true, false));
    try t.expect(!runs(false, false));
    try t.expect(!runs(true, true));
    try t.expect(!runs(false, true));
}

test "Qwen4 TFP6 block plan: unused scratch is zero and the used plan keeps its measured bytes" {
    for ([_]usize{ 1, 16, 32, 128 }) |rows| {
        try t.expectEqual(@as(usize, 0), scratch(2048, 512, rows, false));
    }
    try t.expectEqual(@as(usize, 738432), scratch(2048, 512, 1, true));
    try t.expectEqual(@as(usize, 11814912), scratch(2048, 512, 16, true));
    try t.expectEqual(@as(usize, 23629824), scratch(2048, 512, 32, true));
    try t.expectEqual(@as(usize, 23629824), scratch(2048, 512, 128, true));
}

test "Qwen4 TFP6 block plan: admission at main's exact threshold, switch off, NAX and before M5" {
    const a = t.allocator;
    var p: cfg.Problem = .{};
    var c = try cfg.parse(a, @embedFile("fixtures/tiny-dense.json"), &p);
    defer c.deinit();
    c.hidden = 256;
    c.key_dim = 128;
    c.value_dim = 128;
    c.head_dim = 256;
    c.index_dim = 128;
    c.rotary = 64;
    c.experts = 256;
    c.top_k = 8;
    c.intermediate = 512;
    var o: admission.Options = .{ .capacity = 32, .budget = std.math.maxInt(u64) };
    const rows = try admission.maxBatchRows(o);
    // main's expert estimate: layer bytes plus the routed tiles; the block plan adds nothing it will not allocate.
    const layers: usize = 1 << 20;
    const main = (try admission.Plan.make(&c, .metal, layers, o, &p)).device;
    const cases = [_]struct { on: bool, tensor_units: bool }{ .{ .on = false, .tensor_units = false }, .{ .on = false, .tensor_units = true }, .{ .on = true, .tensor_units = true } };
    for (cases) |case| {
        const charged = layers + scratch(c.hidden, c.intermediate, rows, runs(case.on, case.tensor_units));
        o.budget = main;
        try t.expectEqual(main, (try admission.Plan.make(&c, .metal, charged, o, &p)).device);
        o.budget = main - 1;
        try t.expectError(error.Qwen4PathDoesNotFit, admission.Plan.make(&c, .metal, charged, o, &p));
    }
    // Before M5 with the switch on, the plan's buffers are real and counted.
    const extra = scratch(c.hidden, c.intermediate, rows, runs(true, false));
    try t.expect(extra > 0);
    o.budget = main;
    try t.expectError(error.Qwen4PathDoesNotFit, admission.Plan.make(&c, .metal, layers + extra, o, &p));
    o.budget = main + extra;
    try t.expectEqual(main + extra, (try admission.Plan.make(&c, .metal, layers + extra, o, &p)).device);
}

test "Qwen4 TFP6 block check: its snapshot is in the estimate only with both switches on, on every chip" {
    const check_bytes = @import("metal_tfq6_check.zig").scratch_bytes;
    try t.expectEqual(@as(usize, 25165856), check_bytes);
    for ([_]bool{ false, true }) |tensor_units| {
        const plan_bytes = scratch(2048, 512, 32, runs(true, tensor_units));
        try t.expectEqual(@as(usize, 0), switchScratch(2048, 512, 32, false, false, tensor_units));
        try t.expectEqual(@as(usize, 0), switchScratch(2048, 512, 32, false, true, tensor_units));
        try t.expectEqual(plan_bytes, switchScratch(2048, 512, 32, true, false, tensor_units));
        try t.expectEqual(plan_bytes + check_bytes, switchScratch(2048, 512, 32, true, true, tensor_units));
    }
    const a = t.allocator;
    var p: cfg.Problem = .{};
    var c = try cfg.parse(a, @embedFile("fixtures/tiny-dense.json"), &p);
    defer c.deinit();
    c.hidden = 256;
    c.key_dim = 128;
    c.value_dim = 128;
    c.head_dim = 256;
    c.index_dim = 128;
    c.rotary = 64;
    c.experts = 256;
    c.top_k = 8;
    c.intermediate = 512;
    var o: admission.Options = .{ .capacity = 32, .budget = std.math.maxInt(u64) };
    const rows = try admission.maxBatchRows(o);
    const layers: usize = 1 << 20;
    const main = (try admission.Plan.make(&c, .metal, layers, o, &p)).device;
    // On M5 the block plan stays off, so the check's snapshot is the whole difference from main.
    const charged = layers + switchScratch(c.hidden, c.intermediate, rows, true, true, true);
    try t.expectEqual(layers + check_bytes, charged);
    o.budget = main;
    try t.expectError(error.Qwen4PathDoesNotFit, admission.Plan.make(&c, .metal, charged, o, &p));
    o.budget = main + check_bytes;
    try t.expectEqual(main + check_bytes, (try admission.Plan.make(&c, .metal, charged, o, &p)).device);
    // The check switch alone, without the block switch, leaves main's estimate and threshold.
    o.budget = main;
    try t.expectEqual(main, (try admission.Plan.make(&c, .metal, layers + switchScratch(c.hidden, c.intermediate, rows, false, true, false), o, &p)).device);
}

test {
    _ = @import("metal_tfq6_slice2_plan.zig");
    _ = @import("metal_tfq6_slice2_test.zig");
}
