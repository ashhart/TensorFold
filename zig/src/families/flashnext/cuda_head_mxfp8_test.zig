//! TF_FLASHNEXT_HEAD_MXFP8's host contract: reader, admission, byte plan, re-code parity, and start-up refusals.
const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const environment = @import("sys").environment;
const head = @import("head_mxfp8.zig");
const recode = @import("cuda_head_mxfp8.zig");
const projection = @import("cuda_projection.zig");
const shape = @import("flashnext_memory").shape;
const t = std.testing;
const a = t.allocator;

test "Flash Next MXFP8 head: unset and 0 are off, 1 is on, and blank or any other text is refused by name" {
    try t.expect(!try head.parse(null));
    try t.expect(!try head.parse("0"));
    try t.expect(try head.parse("1"));
    for ([_][]const u8{ "", " ", "\t", " 1", "1 ", "2", "01", "true", "on", "mxfp8" }) |raw|
        try t.expectError(error.InvalidEnvironment, head.parse(raw));
    const rule = environment.rule(head.name);
    try t.expect(rule.scope == .flashnext and rule.kind == .flag and !rule.blank_default);
}

fn model(s: shape.Shape) head.Model {
    return .{ .qwen4_35b = s.id == .qwen4_35b, .vocab = s.vocab, .hidden = s.hidden };
}

test "Flash Next MXFP8 head: off and stored heads keep today's load; on re-codes only Qwen4-35B-A3B's BF16 head" {
    const q = model(shape.qwen4_35b);
    const big = model(shape.flashnext_125b);
    for ([_]bool{ false, true }) |on| for ([_]head.Stored{ .mxfp8, .nvfp4 }) |stored| {
        try t.expectEqual(head.Plan.as_stored, try head.plan(on, q, stored, q.vocab, q.hidden));
        try t.expectEqual(head.Plan.as_stored, try head.plan(on, big, stored, big.vocab, big.hidden));
    };
    try t.expectEqual(head.Plan.bf16, try head.plan(false, q, .bf16, q.vocab, q.hidden));
    try t.expectEqual(head.Plan.bf16, try head.plan(false, big, .bf16, 1, 1)); // off admits what it admits today
    try t.expectEqual(head.Plan.mxfp8, try head.plan(true, q, .bf16, q.vocab, q.hidden));
    try t.expectError(error.HeadMxfp8Shape, head.plan(true, big, .bf16, big.vocab, big.hidden));
    try t.expectError(error.HeadMxfp8Geometry, head.plan(true, q, .bf16, q.vocab - 1, q.hidden));
    try t.expectError(error.HeadMxfp8Geometry, head.plan(true, q, .bf16, q.vocab, q.hidden + 32));
    var odd = q;
    odd.hidden = 2080; // a multiple of 32, not of 64
    try t.expectError(error.HeadMxfp8Geometry, head.plan(true, odd, .bf16, odd.vocab, odd.hidden));
    var none = q;
    none.vocab = 0;
    try t.expectError(error.HeadMxfp8Geometry, head.plan(true, none, .bf16, 0, none.hidden));
    var wide = q;
    wide.vocab = @as(u64, std.math.maxInt(u32)) + 1;
    try t.expectError(error.HeadMxfp8Geometry, head.plan(true, wide, .bf16, wide.vocab, wide.hidden));
    try t.expect(std.mem.startsWith(u8, head.why(error.HeadMxfp8Shape), head.name ++ "=1: "));
    try t.expect(std.mem.startsWith(u8, head.why(error.HeadMxfp8Geometry), head.name ++ "=1: "));
}

test "Flash Next MXFP8 head: the byte plan is the projection's own allocation, about half the BF16 head" {
    try t.expectEqual(@as(u64, 1_017_118_720), try head.bf16Bytes(248320, 2048));
    try t.expectEqual(@as(u64, 248320 * 2048 + 248320 * 64), try head.mxfp8Bytes(248320, 2048));
    for ([_]usize{ 1, 127, 128, 129, 130, 248320 }) |n| {
        const p = cuda.mxfp8.padded(n);
        try t.expectEqual(@as(u64, p * 256 + p * (256 / cuda.mxfp8.group)), try head.mxfp8Bytes(n, 256));
    }
    try t.expectError(error.Overflow, head.mxfp8Bytes(std.math.maxInt(u64), 64));
    try t.expectEqual(@as(usize, head.group), cuda.mxfp8.group);
}

fn weightsBf16(rows: usize, cols: usize, seed: u64) ![]u8 {
    const out = try a.alloc(u8, rows * cols * 2);
    var g = std.Random.SplitMix64.init(seed);
    for (0..rows * cols) |i| {
        // groups spanning 2^-20 to 2^4, signed, with zeros and the occasional outlier
        const exp: i32 = @as(i32, @intCast((i / 32) % 25)) - 20;
        const r = g.next();
        var v = std.math.ldexp(@as(f32, @floatFromInt(r % 1000)) / 999.0, exp);
        if (r % 97 == 0) v *= 37.0;
        if (r % 11 == 0) v = 0;
        if (r & 0x100 != 0) v = -v;
        std.mem.writeInt(u16, out[i * 2 ..][0..2], @truncate(@as(u32, @bitCast(v)) >> 16), .little);
    }
    return out;
}

fn bf16Value(bytes: []const u8, i: usize) f32 {
    return @bitCast(@as(u32, std.mem.readInt(u16, bytes[i * 2 ..][0..2], .little)) << 16);
}

test "Flash Next MXFP8 head: re-coded codes decode through the projection's reader as an f64 reference does" {
    const rows = 130;
    const cols = 256;
    const w = try weightsBf16(rows, cols, 41);
    defer a.free(w);
    const c = try recode.encode(a, w, rows, cols);
    defer c.deinit(a);
    const again = try recode.encode(a, w, rows, cols);
    defer again.deinit(a);
    try t.expectEqualSlices(u8, c.codes, again.codes);
    try t.expectEqualSlices(u8, c.scales, again.scales);
    const got = try projection.dequantMicroBf16(a, c.codes, c.scales, rows, cols, null);
    defer a.free(got);
    for (0..rows * cols) |i| {
        const e: i32 = @as(i32, c.scales[i / head.group]) - 127;
        const want = std.math.ldexp(core.quant.fp8.e4m3(c.codes[i]), e);
        try t.expectEqual(@as(u16, @truncate(@as(u32, @bitCast(@as(f32, @floatCast(want)))) >> 16)), got[i]);
        // round to nearest E4M3: half a step of the value's binade, or of the subnormal step below 2^-6
        const x: f64 = bf16Value(w, i);
        const unit = @abs(x) / std.math.ldexp(@as(f64, 1), e);
        const binade = std.math.ldexp(@as(f64, 1), std.math.frexp(unit).exponent - 4);
        const step = if (unit >= 0x1p-6) binade else 0x1p-9;
        try t.expect(@abs(want - x) <= std.math.ldexp(step / 2, e));
    }
    for (0..rows * cols / head.group) |g| {
        var top: f64 = 0;
        for (0..head.group) |j| top = @max(top, @abs(core.quant.fp8.e4m3(c.codes[g * head.group + j])));
        // no code saturates, and a group's scaled top in (224, 448] rounds to 224 or more
        try t.expect(top <= 448 and (top >= 224 or top == 0));
    }
}

test "Flash Next MXFP8 head: a head already on the MXFP8 grid re-codes to the same BF16 bits" {
    const rows = 4;
    const cols = 128;
    var w: [rows * cols * 2]u8 = undefined;
    var g = std.Random.SplitMix64.init(9);
    for (0..rows * cols / head.group) |grp| {
        const e: i32 = @as(i32, @intCast(grp % 13)) - 9;
        for (0..head.group) |j| {
            // each group's first value is 448 at its scale, so the scale rule picks that scale back
            const r = g.next();
            const sign = @as(u8, @truncate(r >> 56)) & 0x80;
            const code: u8 = if (j == 0) 0x7e else @as(u8, @intCast(r % 0x7f)) | sign;
            const v: f32 = @floatCast(std.math.ldexp(core.quant.fp8.e4m3(code), e));
            const at = (grp * head.group + j) * 2;
            std.mem.writeInt(u16, w[at..][0..2], @truncate(@as(u32, @bitCast(v)) >> 16), .little);
        }
    }
    const c = try recode.encode(a, &w, rows, cols);
    defer c.deinit(a);
    const got = try projection.dequantMicroBf16(a, c.codes, c.scales, rows, cols, null);
    defer a.free(got);
    for (got, 0..) |bits, i| try t.expectEqual(bf16Value(&w, i), @as(f32, @bitCast(@as(u32, bits) << 16)));
}

test "Flash Next MXFP8 head: the re-code refuses non-finite weights and malformed geometry before writing a code" {
    var w: [2 * 64 * 2]u8 = @splat(0);
    for ([_]u16{ 0x7fc0, 0x7f80, 0xff80 }) |bad| {
        std.mem.writeInt(u16, w[70..72], bad, .little);
        try t.expectError(error.HeadMxfp8NonFinite, recode.encode(a, &w, 2, 64));
    }
    @memset(&w, 0);
    try t.expectError(error.HeadMxfp8Geometry, recode.encode(a, &w, 4, 32));
    try t.expectError(error.HeadMxfp8Geometry, recode.encode(a, &w, 0, 64));
    try t.expectError(error.HeadMxfp8Geometry, recode.encode(a, w[1..], 2, 64));
    const c = try recode.encode(a, &w, 2, 64);
    defer c.deinit(a);
    for (c.codes) |code| try t.expectEqual(@as(u8, 0), code);
}

/// Whether `call` sits once in `src`, inside the function `entry` opens, before that function's `first` work.
fn before(src: []const u8, entry: []const u8, call: []const u8, first: []const u8) bool {
    const at = std.mem.indexOf(u8, src, entry) orelse return false;
    const c = std.mem.indexOfPos(u8, src, at, call) orelse return false;
    const f = std.mem.indexOfPos(u8, src, at, first) orelse return false;
    return c < f and std.mem.count(u8, src, call) == 1;
}

test "Flash Next MXFP8 head: every start refuses 1 by name before checkpoint or device work, and 0 passes" {
    try t.expectEqualStrings(head.unwired, head.refusal(true).?);
    try t.expect(head.refusal(false) == null);
    try t.expect(std.mem.startsWith(u8, head.refusal(error.InvalidEnvironment).?, head.name ++ ": "));
    // the expression HIP and XPU ask, and the CUDA and Metal start-up check: the runner leaves the flag unset
    try t.expect(head.refusal(head.enabled()) == null);
    try head.startup();
    // CUDA and Metal open through env_validate.startup first; HIP and XPU ask in their flag refusals
    const startup = "try @import(\"head_mxfp8.zig\").startup();";
    try t.expect(before(@embedFile("env_validate.zig"), "pub fn startup() !void {", startup, "\n}\n"));
    const hip_head = "@import(\"../head_mxfp8.zig\")";
    const hip = "if (" ++ hip_head ++ ".refusal(" ++ hip_head ++ ".enabled())) |why| return why;";
    const hip_entry = "pub fn refusal(o: anytype) ?[]const u8 {";
    try t.expect(before(@embedFile("hip/native.zig"), hip_entry, hip, "mtp_weights.zig"));
    const xpu = "pub const head_mxfp8 = @import(\"head_mxfp8.zig\");";
    try t.expect(std.mem.indexOf(u8, @embedFile("xpu_engine.zig"), xpu) != null);
    const env = "try @import(\"env_validate.zig\").startup();";
    try t.expect(std.mem.indexOf(u8, @embedFile("cuda_lanes_load.zig"), env) != null);
    const metal = @embedFile("engine_load.zig");
    try t.expect(before(metal, "pub fn loadConfigured(", env, "load_admission.checkAdmitted("));
}

test {
    _ = @import("cuda_head_mxfp8_load_test.zig");
}
